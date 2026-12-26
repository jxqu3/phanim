"""Run every test on a machine with a GPU, and say which ones were skipped.

A plain test run passes when the render tests are skipped, so it cannot tell
whether they ran. Run with: uv run python tests/tools/check_gpu.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
ROOT = TESTS.parent


def main() -> int:
    for entry in (ROOT, TESTS):
        sys.path.insert(0, str(entry))
    import parity

    if not parity.gpu_available():
        print("No usable GPU, so the render tests cannot run.", file=sys.stderr)
        return 1
    suite = unittest.defaultTestLoader.discover(str(TESTS), top_level_dir=str(TESTS))
    result = unittest.TextTestRunner().run(suite)
    print(f"\n{len(result.skipped)} skipped:")
    for test, reason in result.skipped:
        print(f"  {test.id()}: {reason}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
