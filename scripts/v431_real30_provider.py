"""CLI adapter for `eval_real30_author_logic.py --stretch-provider`.

Ensures `mr_mem_aml.truespan.{stretch,project_tree,real30_provider}` load from the isolated
`exp/v43.1` worktree even when `eval_real30_author_logic.py` prepends `MR-Mem-dev/src`.
"""

from __future__ import annotations

import sys
from pathlib import Path

V431_TRUESPAN_DIR = Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
V431_SRC_DIR = Path(__file__).resolve().parents[1] / "src"

if str(V431_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V431_SRC_DIR))

import mr_mem_aml.truespan as _ts_pkg  # noqa: E402

if str(V431_TRUESPAN_DIR) not in _ts_pkg.__path__:
    _ts_pkg.__path__.insert(0, str(V431_TRUESPAN_DIR))

from mr_mem_aml.truespan.real30_provider import V431StretchProvider  # noqa: E402


def create_v431_provider() -> V431StretchProvider:
    """Factory callable compatible with `eval_real30_author_logic.load_stretch_provider`."""
    return V431StretchProvider()


__all__ = ["V431StretchProvider", "create_v431_provider"]
