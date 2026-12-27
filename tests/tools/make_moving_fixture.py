"""Record ``tests/fixtures/moving_surfaces.npz`` for ``test_moving_surfaces.py``.

It holds the points from before surfaces had transforms, so do this only if the scene
itself changes. A difference in the engine is what the test is there to find.

    uv run python tests/tools/make_moving_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
for entry in (TESTS, TESTS.parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from test_moving_surfaces import FIXTURE, world_geometry  # noqa: E402

if __name__ == "__main__":
    geometry = world_geometry()
    np.savez_compressed(FIXTURE, **geometry)
    print(f"Wrote {len(geometry)} arrays to {FIXTURE} ({FIXTURE.stat().st_size / 1e3:.0f} KB)")
